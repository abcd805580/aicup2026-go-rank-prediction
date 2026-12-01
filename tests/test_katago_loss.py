"""src.katago_loss（每一手損失幾目）與 src.meta_extra（讓子資訊 / KataGo 加到合併版上）的測試。

用假的 KataGo：每個局面的目差 = 前 t 手的確定性函數，所以每一手的損失可以手算對照。

  python3 tests/test_katago_loss.py
"""

from __future__ import annotations

import json
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.go_board import encode  # noqa: E402
from src.katago_loss import FEATURE_NAMES, features_for, game_features, load_loss, move_losses  # noqa: E402
from src.meta_tied import BASES  # noqa: E402

ok = 0
fail: list[str] = []


def check(name, cond, extra=""):
    global ok
    if cond:
        ok += 1
    else:
        fail.append(f"{name} {extra}")
    print(("  PASS  " if cond else "  FAIL  ") + name + (f"   {extra}" if extra and not cond else ""))


def run(args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True)


def fake_score(idx_color):
    """假引擎的規則：第 i 手（座標 c、顏色 col）讓黑方目差變化 (c % 7 − 3) × (黑 +0.5 / 白 −0.5)。"""
    s = [0.0]
    for c, col in idx_color:
        s.append(s[-1] + ((c % 7) - 3) * (0.5 if col == 1 else -0.5))
    return np.array(s)


print("== move_losses / game_features ==")
mv = np.array([encode(10, 1), encode(20, 2), encode(30, 1), encode(40, 2)], np.int16)
score = np.array([0.0, -2.0, -2.0, 1.0, 4.0])       # 黑下完 -2（黑虧 2）、白下完不變、黑下完 +3、白下完 +3（白虧 3）
loss = move_losses(score, mv)
check("損失的正負（黑虧 2、白 0、黑賺 3、白虧 3）", np.allclose(loss, [2, 0, -3, 3]), str(loss))
f = game_features(score, np.array([.5, .4, .4, .6, .8]), mv, 1)
nm = {n: i for i, n in enumerate(FEATURE_NAMES)}
check("目標（黑）平均損失 = (2 − 3)/2", np.isclose(f[nm["t_loss"]], -0.5), str(f))
check("對手（白）大失誤 >3 的比例 = 0（剛好 3 不算）", f[nm["o_big3"]] == 0)
check("終局目差（目標角度）= 4/30、勝率 0.8", np.isclose(f[nm["t_final"]], 4 / 30) and np.isclose(f[nm["t_finalwin"]], .8))
f2 = game_features(score, np.array([.5, .4, .4, .6, .8]), mv, 2)
check("目標換成白：終局目差變號、勝率 1−0.8", np.isclose(f2[nm["t_final"]], -4 / 30) and np.isclose(f2[nm["t_finalwin"]], .2))
check("局面數不對 → 全 NaN", np.isnan(game_features(score[:3], score[:3], mv, 1)).all())

print("\n== 假的 KataGo：整條管線 ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_kloss_"))
fake = tmp / "fake_katago.py"
fake.write_text(r'''#!/usr/bin/env python3
import json, math, random, sys
GTP = "ABCDEFGHJKLMNOPQRST"
def idx(s):
    return (19 - int(s[1:])) * 19 + GTP.index(s[0])
random.seed(2)
for line in sys.stdin:
    q = json.loads(line)
    if q.get("action") == "query_version":
        print(json.dumps({"id": q["id"], "version": "fake"}), flush=True)
        continue
    assert q["maxVisits"] == 1 and q["includePolicy"] is False
    s = [0.0]
    for col, m in q["moves"]:
        s.append(s[-1] + ((idx(m) % 7) - 3) * (0.5 if col == "B" else -0.5))
    turns = list(q["analyzeTurns"])
    random.shuffle(turns)
    for t in turns:
        print(json.dumps({"id": q["id"], "turnNumber": t,
                          "rootInfo": {"scoreLead": s[t], "winrate": 1 / (1 + math.exp(-s[t] / 5))}}))
    sys.stdout.flush()
''', encoding="utf-8")
fake.chmod(fake.stat().st_mode | stat.S_IEXEC | stat.S_IXGRP | stat.S_IXOTH)
model = tmp / "fake_net.bin.gz"
model.write_bytes(b"x")
train = tmp / "train"
r = run(["src.make_fake_games", "--out", str(train), "--games", "3000", "--players", "150", "--moves", "40",
         "--handicap-frac", "0.3"])
check("假資料", r.returncode == 0, r.stderr[-300:])
# 讓子資訊和等級相關：等級高的目標玩家多半是讓人的一方（執白）
lab = np.load(train / "labels.npy")
hd = np.load(train / "hd.npy")
rng = np.random.default_rng(0)
hd = np.where(rng.random(len(lab)) < 0.4, 1 + (lab >= 5), 0).astype(np.int8)
np.save(train / "hd.npy", hd)
tcol = np.load(train / "target_color.npy")
sid = np.load(train / "set_id.npy")
NAMES = [f"{s}_{b}_{k}" for s in "to" for b in BASES for k in range(10)]


def feats(path, games, keys=None):
    X = rng.normal(size=(len(games), len(NAMES))).astype(np.float32)
    for i, g in enumerate(games):
        if lab[g] >= 0:
            X[i, NAMES.index(f"t_lp_{lab[g]}")] += 1.0
    np.savez(path, X=X, names=np.array(NAMES), games=np.asarray(games), y=lab[games], player=sid[games],
             seed=np.int64(0), set_keys=np.array(keys if keys is not None else [f"p{i}" for i in range(sid.max() + 1)]))


players = np.unique(sid)
fit_p, val_p = players[:100], players[100:]
fit_g = np.nonzero(np.isin(sid, fit_p))[0]
val_g = np.nonzero(np.isin(sid, val_p))[0]
feats(tmp / "fit.npz", fit_g)
feats(tmp / "val_a.npz", val_g)
feats(tmp / "val_b.npz", val_g)
loss_dir = tmp / "loss_val"
r = run(["src.katago_loss", "--data", str(train), "--games-from", str(tmp / "val_a.npz"), "--out", str(loss_dir),
         "--katago", str(fake), "--model", str(model), "--chunk", "300", "--threads", "2",
         "--work-dir", str(tmp / "work")])
check("katago_loss 跑完", r.returncode == 0 and "完成" in r.stdout, (r.stdout + r.stderr)[-500:])
L = load_loss(loss_dir)
check("每盤都有結果、順序和特徵檔一樣", np.array_equal(L["games"], val_g), str(L["games"][:5]))
d_off = np.load(train / "offsets.npy")
d_mv = np.load(train / "moves.npy")
ok_seq, ok_skip = True, True
for i, g in enumerate(val_g[:200]):
    m = d_mv[d_off[g]:d_off[g + 1]].astype(np.int64)
    if hd[g] >= 2:
        ok_skip &= bool(np.isnan(L["score"][i]).all())
        continue
    exp = fake_score([(int(v % 362), int(v // 362) + 1) for v in m])
    ok_seq &= len(L["score"][i]) == len(m) + 1 and np.allclose(L["score"][i], exp)
check("每個局面的目差和手算一致（含亂序回應）", ok_seq)
check("讓子棋（HD≥2）跳過、全 NaN", ok_skip)
r2 = run(["src.katago_loss", "--data", str(train), "--games-from", str(tmp / "val_a.npz"), "--out", str(loss_dir),
          "--katago", str(fake), "--model", str(model), "--chunk", "300", "--work-dir", str(tmp / "work")])
check("再跑一次：全部算過了，不重算", "全部算過了" in r2.stdout, r2.stdout[-300:])
r3 = run(["src.katago_loss", "--data", str(train), "--games-from", str(tmp / "val_a.npz"), "--out", str(loss_dir),
          "--katago", str(fake), "--model", str(model), "--chunk", "100", "--work-dir", str(tmp / "work")])
check("設定不同（chunk）要擋下來", r3.returncode != 0 and "不同設定" in (r3.stdout + r3.stderr))
Xv = features_for(train, loss_dir, val_g)
check("features_for：每盤一列", Xv.shape == (len(val_g), len(FEATURE_NAMES)))
# 假棋只有 40 手：第 60 手以後的階段沒有手，那幾欄是 NaN（meta_extra 補平均）
check("features_for：讓子棋那幾列是 NaN、其他盤整盤統計有值",
      np.isnan(Xv[hd[val_g] >= 2]).all() and np.isfinite(Xv[hd[val_g] < 2][:, :6]).all()
      and np.isnan(Xv[hd[val_g] < 2][:, nm["t_loss_ph1"]]).all())

print("\n== meta_extra ==")
r = run(["src.katago_loss", "--data", str(train), "--games-from", str(tmp / "fit.npz"), "--out", str(tmp / "loss_fit"),
         "--katago", str(fake), "--model", str(model), "--work-dir", str(tmp / "work")])
check("保留玩家的 katago_loss", r.returncode == 0, r.stderr[-300:])
cn = [f"{s}_{b}" for s in "to" for b in BASES]
for nm_, w in (("ca", {"t_lp": 1.0}), ("cb", {"t_lp": 0.8, "o_lp": 0.1})):
    (tmp / f"{nm_}.json").write_text(json.dumps({"best": {"weights": w, "beta": 0.25}, "std": [1.0] * len(cn),
                                                 "channels": cn}), encoding="utf-8")
tests, tfeat = [], []
for split, seed in (("public", 5), ("private", 6)):
    td = tmp / f"test_{split}"
    run(["src.make_fake_games", "--out", str(td), "--games", "300", "--players", "30", "--moves", "40", "--seed", str(seed)])
    keys = [f"{'pub' if split == 'public' else 'priv'}_{i:03d}" for i in range(30)]
    (td / "set_keys.json").write_text(json.dumps(keys), encoding="utf-8")
    tl, tsid = np.load(td / "labels.npy"), np.load(td / "set_id.npy")
    n = len(tl)
    Xt = rng.normal(size=(n, len(NAMES))).astype(np.float32)
    np.savez(tmp / f"tf_{split}.npz", X=Xt, names=np.array(NAMES), games=np.arange(n), y=tl, player=tsid,
             seed=np.int64(0), set_keys=np.array(keys))
    run(["src.katago_loss", "--data", str(td), "--games-from", str(tmp / f"tf_{split}.npz"),
         "--out", str(tmp / f"loss_{split}"), "--katago", str(fake), "--model", str(model), "--work-dir", str(tmp / "work")])
    tests.append(td)
base = ["src.meta_extra", "--data", str(train), "--fit-feats", str(tmp / "fit.npz"), "--fit-choice", str(tmp / "cb.json"),
        "--member", str(tmp / "ca.json"), str(tmp / "val_a.npz"), str(tmp / "tf_public.npz"), str(tmp / "tf_private.npz"),
        "--member", str(tmp / "cb.json"), str(tmp / "val_b.npz"), str(tmp / "tf_public.npz"), str(tmp / "tf_private.npz"),
        "--test-data", str(tests[0]), str(tests[1])]
r = run(base + ["--out", str(tmp / "ex1")])
js = json.loads((tmp / "ex1" / "meta_extra_choice.json").read_text(encoding="utf-8")) if r.returncode == 0 else {}
check("沒有 KataGo 結果：只跑 hcap", r.returncode == 0 and [x["variant"] for x in js.get("rows", [])] == ["hcap"],
      (r.stdout + r.stderr)[-500:])
check("讓子資訊和等級相關時，保留玩家上的 w > 0", js and js["rows"][0]["w"] > 0, str(js.get("rows")))
r = run(base + ["--fit-loss", str(tmp / "loss_fit"), "--eval-loss", str(loss_dir),
                "--test-loss", str(tmp / "loss_public"), str(tmp / "loss_private"),
                "--out", str(tmp / "ex2"), "--submission", str(tmp / "sub.csv"), "--write-anyway"])
js = json.loads((tmp / "ex2" / "meta_extra_choice.json").read_text(encoding="utf-8")) if r.returncode == 0 else {}
check("三個變體都跑", r.returncode == 0 and [x["variant"] for x in js.get("rows", [])] == ["hcap", "kata", "both"],
      (r.stdout + r.stderr)[-800:])
rows = (tmp / "sub.csv").read_text().splitlines() if (tmp / "sub.csv").exists() else []
check("submission：表頭、public 在前、題數", rows[:1] == ["question_id,pred_rank"] and len(rows) == 61
      and rows[1].startswith("pub_") and rows[-1].startswith("priv_"), str(rows[:2]))
r = run(base + ["--variants", "kata", "--out", str(tmp / "ex3")])
check("要 KataGo 變體卻沒給 --fit-loss：擋下來", r.returncode != 0 and "--fit-loss" in (r.stdout + r.stderr))

print(f"\n{ok} passed, {len(fail)} failed")
for f_ in fail:
    print("  -", f_)
sys.exit(1 if fail else 0)
