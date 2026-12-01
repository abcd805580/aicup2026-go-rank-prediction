"""「對手的棋」：PackedGoGames.with_side、讓先平移、src.opponent_eval 端到端
（a=0 那一列要和 choose_submission 的分數一模一樣）、predict_rank --opponent-weight。

    python -m tests.test_opponent
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.opponent_eval import shift_hd1  # noqa: E402
from src.packed_dataset import PackedGoGames  # noqa: E402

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


tmp = Path(tempfile.mkdtemp(prefix="aicup_opp_"))
data = tmp / "dummy"
r = run(["src.make_fake_games", "--out", str(data), "--games", "400", "--players", "40", "--moves", "40",
         "--handicap-frac", "0.1"])
check("假資料", r.returncode == 0, r.stderr[-300:])

print("== with_side ==")
base = PackedGoGames(data, k=4, train=False)
opp = base.with_side("opponent")
g = 3
_, tc_t, _ = base.game_input(g)
_, tc_o, _ = opp.game_input(g)
check("對手的顏色和目標相反", tc_t in (1, 2) and tc_o == 3 - tc_t, f"{tc_t} {tc_o}")
check("原本的資料不受影響（shallow copy）", base.side == "target" and opp.side == "opponent")
mv = base.game_moves(g)
rng = np.random.default_rng(0)
pl = opp._pick_plies(mv, tc_o, rng)
check("取到的都是對手的手", all(int(mv[t]) // 362 + 1 == tc_o for t in pl), str(pl))
hd_game = int(np.nonzero(base.hd >= 2)[0][0])
for mode in ("fix-actual", "flip", "off"):
    bt = base.with_handicap(mode)
    ot = bt.with_side("opponent")
    s1, c1, o1 = bt.game_input(hd_game)
    s2, c2, o2 = ot.game_input(hd_game)
    check(f"讓子棋（{mode}）：盤面一樣、只換成另一方", np.array_equal(s1, s2) and o1 == o2 and c2 == 3 - c1)
try:
    base.with_side("all")
    check("不合法的 side 會報錯", False)
except ValueError:
    check("不合法的 side 會報錯", True)
tr_both = PackedGoGames(data, k=16, train=True).with_side("both")
cols = set()
for gg in range(20):
    seq_, tc_, off_ = tr_both.game_input(gg)
    pl = tr_both._pick_plies(seq_[off_:], 0, np.random.default_rng(gg)) + off_
    cols |= {int(seq_[t]) // 362 + 1 for t in pl}
    x_, y_, g_ = tr_both[gg]
    if y_ != int(tr_both.labels[gg]):
        cols.add(-1)
check("both：取到雙方的手、標籤仍是目標玩家的等級", cols == {1, 2}, str(cols))
check("both：game_input 回傳的仍是目標玩家的顏色", tr_both.game_input(g)[1] == tc_t)

print("\n== 讓先平移 ==")
lp = np.tile(np.arange(10, dtype=float), (4, 1))         # 每一列 = 對手各等級的分數 0..9
hd = np.array([0, 1, 1, 1])
tc = np.array([1, 1, 2, 0])
sh = shift_hd1(lp, hd, tc)
check("互先不動", np.array_equal(sh[0], lp[0]))
check("讓先、目標執黑（較弱）：P(目標=k) 用對手 k+1", np.array_equal(sh[1], np.r_[np.arange(1, 10), 9]))
check("讓先、目標執白（較強）：P(目標=k) 用對手 k-1", np.array_equal(sh[2], np.r_[0, np.arange(0, 9)]))
check("沒有顏色資訊不動", np.array_equal(sh[3], lp[3]))

print("\n== opponent_eval：a=0 要和 choose_submission 一樣 ==")
ckd = tmp / "ckpt"
common = ["--data", str(data), "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
          "--eval-every", "40", "--save-every", "40", "--log-every", "40", "--workers", "0",
          "--warmup", "10", "--val-players-per-rank", "2", "--steps", "40", "--augment", "d4"]
tr = run(["src.train_rank", "--ckpt", str(ckd / "rA"), "--model", "policy"] + common)
check("訓練一個小模型", tr.returncode == 0, tr.stderr[-300:])
ck = ckd / "rA" / "last.pt"
ev = run(["src.opponent_eval", "--data", str(data), "--ckpt", str(ck), "--out", str(tmp / "opp"),
          "--batch-games", "16", "--workers", "0"])
check("opponent_eval 跑完", ev.returncode == 0 and "誠實估計" in ev.stdout and "讓先平移" in ev.stdout,
      (ev.stdout + ev.stderr)[-600:])
cs = run(["src.choose_submission", "--data", str(data), "--ckpt-dir", str(ckd), "--candidates", "rA",
          "--k", "0", "--tta", "d4", "--batch-games", "16", "--workers", "0", "--out", str(tmp / "c.json")])
if ev.returncode == 0 and cs.returncode == 0:
    js = json.loads((tmp / "opp" / "opponent_eval__rA.json").read_text(encoding="utf-8"))
    res, rec = js["rows"], js["recommended"]
    row = json.loads((tmp / "c.json").read_text(encoding="utf-8"))["table"][0]
    check("a=0 和 choose_submission 完全一樣", abs(res["a=0.0"]["q_final"] - row["q_final"]) < 1e-9
          and abs(res["a=0.0"]["score_bayes"] - row["score_bayes"]) < 1e-9, f"{res['a=0.0']['q_final']} vs {row['q_final']}")
    check("11 個權重 + 10 個平移", len(res) == 21 and "a=1.0" in res and "a=0.5｜讓先平移" in res, str(list(res)))
    check("推薦設定是不平移、同一批最高分的那個",
          rec["opponent_weight"] in [round(0.1 * i, 1) for i in range(11)]
          and abs(rec["q_final"] - max(v["q_final"] for k, v in res.items() if "平移" not in k)) < 1e-12, str(rec))
    check("誠實估計有寫進結果", "gain" in js["honest"] and sum(js["honest"]["picks"].values()) == 300)
    check("印出正式推論的參數", "--opponent-weight" in ev.stdout)
else:
    check("choose_submission 也跑完", False, (cs.stdout + cs.stderr)[-400:])
ev2 = run(["src.opponent_eval", "--data", str(data), "--ckpt", str(ck), "--out", str(tmp / "opp"),
           "--batch-games", "16", "--workers", "0"])
check("重跑直接讀快取", ev2.returncode == 0 and (tmp / "opp" / "lp_opponent__rA.npz").exists())

print("\n== predict_rank --opponent-weight ==")
pc = tmp / "predcache"


def pred(tag, w, extra=()):
    return run(["src.predict_rank", "--data", str(data), "--ckpt", str(ck), "--out", str(tmp / f"p_{tag}.csv"),
                "--k", "0", "--tta", "d4", "--tau", "2.5", "--beta", "0.25", "--by-set", "--batch-games", "16",
                "--workers", "0", "--cache-dir", str(pc), "--save-probs", str(tmp / f"p_{tag}.npy"),
                *(["--opponent-weight", str(w)] if w is not None else []), *extra])


p_none = pred("none", None)
p0 = pred("w0", 0)
check("不給 / 給 0：輸出一模一樣、只算目標玩家", p_none.returncode == 0 and p0.returncode == 0
      and (tmp / "p_none.csv").read_text() == (tmp / "p_w0.csv").read_text() and "對手" not in p0.stdout,
      (p0.stdout + p0.stderr)[-400:])
p5 = pred("w5", 0.5)
check("a=0.5：目標玩家用快取、對手新算", p5.returncode == 0 and "目標玩家：用快取" in p5.stdout
      and "對手：推論完成" in p5.stdout and "對手權重 0.5" in p5.stdout, (p5.stdout + p5.stderr)[-400:])
p1 = pred("w1", 1.0)
check("a=1：兩方都用快取", p1.returncode == 0 and p1.stdout.count("用快取") == 2, p1.stdout[-300:])
if p0.returncode == 0 and p5.returncode == 0 and p1.returncode == 0:
    l0, l5, l1 = (np.log(np.load(tmp / f"p_{t}.npy")) for t in ("w0", "w5", "w1"))
    mix = 0.5 * l0 + 0.5 * l1
    mix = mix - mix.max(1, keepdims=True)
    mix = mix - np.log(np.exp(mix).sum(1, keepdims=True))
    check("a=0.5 = 兩方 log 機率各半再正規化", np.allclose(l5, mix, atol=1e-6), f"{np.abs(l5 - mix).max()}")
    check("a>0 的每盤機率加起來是 1", np.allclose(np.exp(l5).sum(1), 1) and np.allclose(np.exp(l1).sum(1), 1))
    check("對手的分數和目標玩家不一樣", not np.allclose(l0, l1))
pb = pred("bad", 1.5)
check("權重超出 0～1 會報錯", pb.returncode != 0 and "0～1" in pb.stderr, pb.stderr[-200:])

print("\n== 訓練取雙方的手 + 從 checkpoint 微調（v2026-11-05d）==")
tb = run(["src.train_rank", "--ckpt", str(ckd / "rB"), "--model", "policy", "--train-side", "both",
          "--init-from", str(ck), "--lr", "3e-4"] + common)
check("--train-side both --init-from 訓練成功", tb.returncode == 0 and "[init] 權重來自" in tb.stdout
      and "訓練取雙方的手" in tb.stdout, (tb.stdout + tb.stderr)[-500:])
import torch  # noqa: E402
ckB = torch.load(ckd / "rB" / "last.pt", map_location="cpu", weights_only=False)
check("checkpoint 記下 train_side 與 init_from", ckB["args"].get("train_side") == "both"
      and str(ckB["args"].get("init_from")).endswith("last.pt"))
tb2 = run(["src.train_rank", "--ckpt", str(ckd / "rB"), "--model", "policy", "--train-side", "both",
           "--init-from", str(ck), "--lr", "3e-4"] + common)
check("練完再跑一次直接跳過（不會重新載入 init）", tb2.returncode == 0 and "已經練完" in tb2.stdout
      and "[init]" not in tb2.stdout, tb2.stdout[-300:])
bad = run(["src.train_rank", "--ckpt", str(ckd / "rBad"), "--model", "policy", "--init-from", str(ck)]
          + [x if x != "1" else "2" for x in common])
check("--init-from 架構不同會擋下", bad.returncode != 0 and "架構和這次不同" in (bad.stdout + bad.stderr),
      (bad.stdout + bad.stderr)[-300:])
ckBp = ckd / "rB" / "last.pt"
ev3 = run(["src.opponent_eval", "--data", str(data), "--ckpt", str(ckBp), "--out", str(tmp / "opp_rB"),
           "--batch-games", "16", "--workers", "0"])
check("opponent_eval 也能跑微調的模型", ev3.returncode == 0, (ev3.stdout + ev3.stderr)[-300:])

print("\n== opponent_combo：多個模型 × 對手權重 ==")
od = tmp / "oppdir"
for name, srcdir in (("rA", tmp / "opp"), ("rB", tmp / "opp_rB")):
    (od / name).mkdir(parents=True, exist_ok=True)
    for side in ("target", "opponent"):
        (od / name / f"lp_{side}__{name}.npz").write_bytes((srcdir / f"lp_{side}__{name}.npz").read_bytes())
oc = run(["src.opponent_combo", "--data", str(data), "--ckpt-dir", str(ckd), "--opp-dir", str(od),
          "--runs", "rA", "rB", "--current", "rA:0.8"])
check("opponent_combo 跑完", oc.returncode == 0 and "誠實估計" in oc.stdout and "目前交的" in oc.stdout,
      (oc.stdout + oc.stderr)[-600:])
if oc.returncode == 0:
    cj = json.loads((od / "combo_choice.json").read_text(encoding="utf-8"))
    rows_ = cj["rows"]
    check("3 個組合 × 11 個權重", len(rows_) == 33 and "rA+rB｜a=0.5" in rows_, str(len(rows_)))
    check("rA｜a=0.8 和 opponent_eval 的 a=0.8 一樣",
          abs(rows_["rA｜a=0.8"]["q_final"] - res["a=0.8"]["q_final"]) < 1e-9)
    rec = cj["recommended"]
    check("推薦設定有模型清單與權重", isinstance(rec["runs"], list) and 0 <= rec["opponent_weight"] <= 1
          and rec["current"] == "rA｜a=0.8", str(rec))
bad2 = run(["src.opponent_combo", "--data", str(data), "--ckpt-dir", str(ckd), "--opp-dir", str(od),
            "--runs", "rA", "--current", "rB:0.8"])
check("--current 的模型不在 --runs 裡會報錯", bad2.returncode != 0)

print("\n== predict_rank：多個模型 + 對手權重 ==")
def pred2(tag, ckpts, w):
    return run(["src.predict_rank", "--data", str(data), "--ckpt", *map(str, ckpts), "--out", str(tmp / f"q_{tag}.csv"),
                "--k", "0", "--tta", "none", "--by-set", "--batch-games", "16", "--workers", "0",
                "--cache-dir", str(pc), "--save-probs", str(tmp / f"q_{tag}.npy"), "--opponent-weight", str(w)])
outs = {t: pred2(t, c, w) for t, c, w in (("A0", [ck], 0), ("B0", [ckBp], 0), ("A1", [ck], 1), ("B1", [ckBp], 1),
                                          ("AB5", [ck, ckBp], 0.5))}
check("各種組合都跑完", all(o.returncode == 0 for o in outs.values()),
      " | ".join((o.stdout + o.stderr)[-200:] for o in outs.values() if o.returncode))
if all(o.returncode == 0 for o in outs.values()):
    L = {t: np.log(np.load(tmp / f"q_{t}.npy")) for t in outs}
    mix = 0.5 * (L["A0"] + L["B0"]) / 2 + 0.5 * (L["A1"] + L["B1"]) / 2
    mix = mix - mix.max(1, keepdims=True)
    mix = mix - np.log(np.exp(mix).sum(1, keepdims=True))
    check("ensemble = 各模型每盤 log 機率平均，再和對手混合", np.allclose(L["AB5"], mix, atol=1e-5),
          f"{np.abs(L['AB5'] - mix).max()}")
    check("ensemble 用各模型自己的快取", outs["AB5"].stdout.count("用快取") == 4, outs["AB5"].stdout[-400:])

print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for x in fail:
        print("  -", x)
    sys.exit(1)
