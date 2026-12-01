"""讓子棋（官方 Q&A 2026-10-22，Q13）：讓子數的解析、讓子石還原、四種處理方式、color 欄位意思的判斷、
訓練 / 評估 / 推論的串接。

    python -m tests.test_handicap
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

from src.go_board import (HANDICAP_IDX, NEIGH, PASS, decode, encode, final_board,  # noqa: E402
                          handicap_prefix, swap_colors)
from src.handicap import (color_trend, decide_from_trend, hd_share, inference_mode, model_mode,  # noqa: E402
                          read_decision, resolve_train)
from src.packed_dataset import HANDICAP_MODES, PackedGoGames  # noqa: E402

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


def idx(s):        # SGF 座標 -> 0..360
    return (ord(s[1]) - 97) * 19 + (ord(s[0]) - 97)


print("== 讓子石的位置與黑白對調 ==")
table = {2: "pd dp", 3: "pd dp dd", 4: "pd dp dd pp", 5: "pd dp dd pp jj", 6: "pd dp dd pp dj pj",
         7: "pd dp dd pp dj pj jj", 8: "pd dp dd pp dj pj jd jp", 9: "pd dp dd pp dj pj jd jp jj"}
check("讓 2～9 子的星位和官方 Q&A 的表一致",
      all(HANDICAP_IDX[h] == [idx(s) for s in table[h].split()] for h in table))
pre = handicap_prefix(4)
check("讓 4 子的開局 = 黑、白 pass 交錯（7 手）",
      [decode(v) for v in pre] == [(idx("pd"), 1), (PASS, 2), (idx("dp"), 1), (PASS, 2),
                                   (idx("dd"), 1), (PASS, 2), (idx("pp"), 1)])
check("讓先或互先不補子", handicap_prefix(1).size == 0 and handicap_prefix(0).size == 0)
mv = np.array([encode(idx("pp"), 1), encode(idx("dd"), 2), encode(PASS, 1)], np.int16)
check("黑白對調、座標不變，對調兩次還原", [decode(v) for v in swap_colors(mv)] ==
      [(idx("pp"), 2), (idx("dd"), 1), (PASS, 2)] and np.array_equal(swap_colors(swap_colors(mv)), mv))

print("\n== 打包時存下讓子數 ==")
tmp = Path(tempfile.mkdtemp(prefix="aicup_hcp_"))
raw = tmp / "raw"
raw.mkdir()
rows = [["p1", "g_0000001", "3D", "B", "(;CA[UTF-8]HD[0]RE[B+2.5];B[pd];W[dp];B[pp];W[dd];B[qf];W[cf])"],
        # 官方 Q&A 的例子：(;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd];...
        ["p1", "g_0000002", "3D", "W", "(;CA[UTF-8]HD[2]RE[W+R];B[pp];W[dd];B[qc];W[cq];B[qq];W[cc])"],
        ["p2", "g_0000003", "3D", "B", "(;CA[UTF-8]HD[1]RE[W+0.5];B[pd];W[dp];B[pp];W[dd])"],
        ["p2", "g_0000004", "3D", "B", "(;CA[UTF-8]RE[B+R];B[pd];W[dp];B[pp];W[dd])"]]
with (raw / "train_3D.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["player_id", "game_id", "rank", "color", "sgf_content"])
    w.writerows(rows)
pk = tmp / "packed"
r = run(["src.sgf_to_packed", "--input", str(raw), "--out", str(pk)])
check("打包成功", r.returncode == 0, (r.stdout + r.stderr)[-300:])
hd = np.load(pk / "hd.npy") if (pk / "hd.npy").exists() else None
check("hd.npy = 0, 2, 1, 0（沒寫 HD 的算 0）", hd is not None and hd.tolist() == [0, 2, 1, 0], str(hd))
meta = json.loads((pk / "meta.json").read_text(encoding="utf-8"))
check("meta 有讓子數統計", meta.get("handicap_counts", {}).get("HD2-9 讓子") == 1, str(meta.get("handicap_counts")))
rd = run(["src.sgf_to_packed", "--input", str(raw), "--dry-run"])
check("--dry-run 印出讓子數", "讓子=" in rd.stdout, rd.stdout[-300:])
old = tmp / "old_packed"
old.mkdir()
for f in ["moves.npy", "offsets.npy", "labels.npy", "target_color.npy", "set_id.npy", "game_ids.json", "meta.json"]:
    (old / f).write_bytes((pk / f).read_bytes())
ro = run(["src.sgf_to_packed", "--input", str(tmp / "no_such_dir"), "--out", str(old)])
check("舊版打包（沒有 hd.npy）且原始檔不在：清楚要求重新打包",
      ro.returncode != 0 and "重新打包" in (ro.stdout + ro.stderr), (ro.stdout + ro.stderr)[-300:])
tq = tmp / "tests"
tq.mkdir()
cols = ["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, 21)] + [f"color_{i}" for i in range(1, 21)]
with (tq / "rank_test_public.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, cols)
    w.writeheader()
    w.writerow({"question_id": "pub_q_0001", "num_games": 2, "sgf_1": rows[1][4], "color_1": "W",
                "sgf_2": rows[0][4], "color_2": "B"})
rt = run(["src.sgf_to_packed", "--input", str(tq), "--out", str(tmp / "packed_test")])
check("測試題也存讓子數", rt.returncode == 0 and np.load(tmp / "packed_test" / "hd.npy").tolist() == [2, 0],
      (rt.stdout + rt.stderr)[-300:])

print("\n== 四種處理方式（官方 Q&A 的例子：讓 2 子，color 欄位 = W）==")
ds = PackedGoGames(pk, k=0, min_ply=0, train=False)
check("讀到 hd.npy", ds.has_hd and ds.hd.tolist() == [0, 2, 1, 0])
seq_off, tc_off, off_off = ds.with_handicap("off").game_input(1)
check("off：原樣，取標記 W 的手", np.array_equal(seq_off, ds.game_moves(1)) and tc_off == 2 and off_off == 0)
seq_f, tc_f, off_f = ds.with_handicap("flip").game_input(1)
check("flip：不補子，取標記 B 的手（color 是實際顏色 W = 標記 B）", np.array_equal(seq_f, ds.game_moves(1)) and tc_f == 1)
seq_l, tc_l, off_l = ds.with_handicap("fix-label").game_input(1)
seq_a, tc_a, off_a = ds.with_handicap("fix-actual").game_input(1)
want = [(idx("pd"), 1), (PASS, 2), (idx("dp"), 1), (idx("pp"), 2), (idx("dd"), 1)]
check("fix：補上 pd、dp 兩顆黑子，之後黑白對調（W[pp];B[dd];…）",
      [decode(v) for v in seq_l[:5]] == want and off_l == 3, str([decode(v) for v in seq_l[:5]]))
check("fix-label：color W 指的是標記 → 實際是黑", tc_l == 1)
check("fix-actual：color W 就是實際的白", tc_a == 2)
b = final_board(seq_a, NEIGH)
check("補完的盤面：pd、dp 是黑子，pp 是白子", b[idx("pd")] == 1 and b[idx("dp")] == 1 and b[idx("pp")] == 2)
same = all(np.array_equal(ds.with_handicap(m).game_input(g)[0], ds.game_moves(g)) and
           ds.with_handicap(m).game_input(g)[1] == int(ds.tcolor[g]) for m in HANDICAP_MODES for g in (0, 2, 3))
check("互先、讓先的棋四種方式都不動", same)
dk = PackedGoGames(pk, k=2, min_ply=0, train=False).with_handicap("fix-actual").subset([1], train=False)
planes, _, _ = dk[0]
check("fix 取樣：取到的是目標玩家（實際白）的手，局面裡看得到讓子石（對方子平面）",
      planes.shape[0] == 2 and all(planes[i, 1].reshape(-1)[idx("pd")] == 1 for i in range(2)))
dk2 = PackedGoGames(pk, k=0, min_ply=2, train=False).with_handicap("fix-actual").subset([1], train=False)
check("min_ply 從真正的第一手算起（不算讓子石）", dk2[0][0].shape[0] == 2, str(dk2[0][0].shape))
dd = PackedGoGames(tmp / "packed_test", k=1, train=False)
check("沒有 hd.npy 的舊資料：當成全部互先", not PackedGoGames(old, k=1).has_hd and
      PackedGoGames(old, k=1).hd.tolist() == [0, 0, 0, 0] and dd.has_hd)

print("\n== color 欄位的意思：不用模型的判斷 ==")
rng = np.random.default_rng(0)
n = 60000
lab = rng.integers(0, 10, n)
hdv = rng.choice([0, 1, 2, 3, 4], n, p=[0.7, 0.2, 0.04, 0.03, 0.03])
p_weak_black = 0.85 - 0.07 * lab            # 等級越高，越少當實際的黑棋（弱的一方）
actual_black = rng.random(n) < p_weak_black
tc_hd1 = np.where(actual_black, 1, 2)
for truth in ("actual", "label"):
    tc = np.where(hdv == 0, rng.integers(1, 3, n), tc_hd1)
    if truth == "label":                     # 讓子棋的 color 欄位跟著棋譜標記：實際黑 = 標記 W
        tc = np.where(hdv >= 2, 3 - tc, tc)
    tr = color_trend(lab, tc, hdv)
    dec, why = decide_from_trend(tr)
    check(f"資料其實是 {truth} → 判斷為 {truth}", dec == truth, why)
flat = color_trend(lab, rng.integers(1, 3, n), hdv)
check("沒有趨勢時不硬判", decide_from_trend(flat)[0] is None, decide_from_trend(flat)[1])


def trend_from(frac_by_group):
    """用「各等級的盤數與 color 是 B 的比例」做出 color_trend 的輸入。"""
    L, T, H = [], [], []
    for h, rows_ in frac_by_group.items():
        for lv, (f, n_) in enumerate(rows_):
            nb = int(round(f * n_))
            L += [lv] * n_; H += [h] * n_; T += [1] * nb + [2] * (n_ - nb)
    return color_trend(np.array(L), np.array(T), np.array(H))


# 官方 v1.1 實測（2026-11-04，100 萬盤）：各等級 (color 是 B 的比例, 盤數)
V11 = {1: [(.543, 32431), (.515, 25663), (.511, 21423), (.513, 15958), (.392, 14339), (.403, 14336),
           (.422, 8753), (.546, 9144), (.503, 12659), (.435, 16263)],
       2: [(.637, 2878), (.592, 1672), (.634, 1320), (.661, 1761), (.638, 2787), (.671, 2772),
           (.745, 4578), (.643, 3582), (.774, 6754), (.275, 8317)]}
dv, wv = decide_from_trend(trend_from(V11))
check("官方 v1.1 的實測比例 → actual（斜率、兩端都同方向）", dv == "actual", wv)
check("判斷理由寫出兩種量法", "斜率" in wv and "兩端" in wv, wv)
# 斜率同方向、但兩端反方向（中間幾級拉動斜率）→ 不硬判
odd = {1: [(.60 - .02 * i, 3000) for i in range(10)],
       2: [(.40, 3000)] + [(.80 - .04 * i, 3000) for i in range(1, 9)] + [(.55, 3000)]}
do, wo = decide_from_trend(trend_from(odd))
check("斜率和兩端不一致：不下結論（交給模型）", do is None and "不一致" in wo, wo)

print("\n== 設定的解析 ==")
r1 = None
try:
    resolve_train(True, "auto", pk)
except SystemExit as e:
    r1 = str(e)
check("auto 但還沒跑讓子棋檢查：清楚停下來", r1 is not None and "src.handicap" in r1, str(r1))
(pk / "handicap.json").write_text(json.dumps({"color": "actual", "legacy_infer": "flip", "hd_share": {"HD0": 0.1}}),
                                  encoding="utf-8")
r2 = None
try:
    resolve_train(True, "auto", pk)
except SystemExit as e:
    r2 = str(e)
check("handicap.json 是用別份資料算的（讓子比例對不上）：訓練停下來要求重跑", r2 is not None and "6.0" in r2, str(r2))
check("過期的 handicap.json：推論不採用它的建議", read_decision(pk) is None and inference_mode([{}], pk)[0] == "off")
(pk / "handicap.json").write_text(json.dumps({"color": "actual", "legacy_infer": "flip",
                                              "hd_share": hd_share(np.load(pk / "hd.npy"))}), encoding="utf-8")
check("auto 讀 handicap.json", resolve_train(True, "auto", pk) == (True, "actual"))
check("舊 checkpoint（沒有參數）= off", model_mode({}) == "off")
check("舊模型推論：照讓子棋檢查的建議", inference_mode([{}], pk) == ("flip", "讓子棋檢查對舊模型的建議"))
check("有補子訓練的模型：照它的設定（ensemble 也是）",
      inference_mode([{}, {"handicap_stones": True, "handicap_color": "actual"}], pk)[0] == "fix-actual")
check("指定就照指定", inference_mode([{}], pk, "fix-label")[0] == "fix-label")
check("沒有資料夾資訊的舊模型：off", inference_mode([{}], None)[0] == "off")

print("\n== 串接：讓子棋檢查 → 訓練 → 評估 → 挑設定 → 推論 ==")
fake = tmp / "fake"
r = run(["src.make_fake_games", "--out", str(fake), "--games", "800", "--players", "80", "--moves", "40",
         "--handicap-frac", "0.15"])
check("假資料帶讓子數", r.returncode == 0 and (np.load(fake / "hd.npy") >= 2).mean() > 0.05)
ckd = tmp / "ckpt"
common = ["--data", str(fake), "--k", "2", "--batch-games", "16", "--ch", "16", "--blocks", "1",
          "--eval-every", "30", "--save-every", "30", "--log-every", "30", "--workers", "0",
          "--warmup", "5", "--val-players-per-rank", "2", "--steps", "30", "--model", "policy"]
t0 = run(["src.train_rank", "--ckpt", str(ckd / "rOld")] + common)
check("舊做法訓練一個小模型", t0.returncode == 0, (t0.stdout + t0.stderr)[-300:])
tb = run(["src.train_rank", "--ckpt", str(ckd / "rBad")] + common + ["--handicap", "fix", "--handicap-color", "auto"])
check("auto 但沒有 handicap.json：訓練不開始", tb.returncode != 0 and "src.handicap" in (tb.stdout + tb.stderr))
hc = run(["src.handicap", "--data", str(fake), "--ckpt", str(ckd / "rOld" / "last.pt"), "--train-games", "40",
          "--batch-games", "16", "--workers", "0", "--copy-to", str(tmp / "copy")])
check("讓子棋檢查（含模型）成功", hc.returncode == 0, (hc.stdout + hc.stderr)[-500:])
dec = json.loads((fake / "handicap.json").read_text(encoding="utf-8")) if hc.returncode == 0 else {}
check("寫出 color、模型證據、舊模型推論建議",
      dec.get("color") in ("label", "actual") and "model_check" in dec and dec.get("legacy_infer") in HANDICAP_MODES,
      str(dec)[:300])
check("另外複製一份", (tmp / "copy" / "handicap.json").exists())
check("印出四種處理方式", all(m in hc.stdout for m in HANDICAP_MODES), hc.stdout[-400:])
tf = run(["src.train_rank", "--ckpt", str(ckd / "rFix")] + common + ["--handicap", "fix", "--handicap-color", "auto",
                                                                    "--init-seed", "3"])
check("--handicap fix --handicap-color auto 訓練成功", tf.returncode == 0, (tf.stdout + tf.stderr)[-300:])
check("訓練開頭印出讓子棋處理方式", f"讓子棋 fix-{dec.get('color')}" in tf.stdout, tf.stdout[:600])
from src.train_rank import load_ckpt  # noqa: E402
args = load_ckpt(ckd / "rFix" / "last.pt", "cpu")["args"]
check("checkpoint 記下解析後的設定（不是 auto）",
      args.get("handicap_stones") is True and args.get("handicap_color") == dec.get("color"), str(args)[:200])
lines0 = [x for x in t0.stdout.splitlines() if x.startswith("驗證集")]
lines1 = [x for x in tf.stdout.splitlines() if x.startswith("驗證集")]
check("驗證玩家和舊做法完全一樣", lines0 and lines0 == lines1)
ev = run(["src.eval_rank", "--data", str(fake), "--ckpt", str(ckd / "rFix" / "last.pt"), "--k", "2",
          "--tta", "none", "--batch-games", "16", "--workers", "0"])
check("eval_rank 成功並印出讓子棋處理方式", ev.returncode == 0 and "讓子棋：驗證玩家" in ev.stdout,
      (ev.stdout + ev.stderr)[-400:])
log_q = [x for x in (ckd / "rFix" / "log.csv").read_text(encoding="utf-8").splitlines() if x.startswith("30,")][-1]
res = json.loads((ckd / "rFix" / "eval_last.json").read_text(encoding="utf-8"))["results"]
check("表一仍精確重現訓練時的分數（用訓練時的處理方式）",
      abs(res["驗證玩家|k=2|none"]["score_question"] - float(log_q.split(",")[-1])) < 1e-9)
cs = run(["src.choose_submission", "--data", str(fake), "--ckpt-dir", str(ckd), "--out", str(tmp / "choice.json"),
          "--candidates", "rOld", "rFix", "rOld+rFix", "--k", "2", "--tta", "d4", "--batch-games", "16",
          "--workers", "0"])
check("choose_submission 成功", cs.returncode == 0, (cs.stdout + cs.stderr)[-400:])
tab = json.loads((tmp / "choice.json").read_text(encoding="utf-8"))["table"] if cs.returncode == 0 else []
hm = {r_["candidate"]: r_["handicap"] for r_ in tab}
check("每個候選各自的處理方式：舊模型照建議、補子模型照訓練設定、混合照補子模型",
      hm.get("rOld") == dec.get("legacy_infer") and hm.get("rFix") == f"fix-{dec.get('color')}"
      and hm.get("rOld+rFix") == f"fix-{dec.get('color')}", str(hm))
outs = {}
for mode in ("off", "fix-actual"):
    pr = run(["src.predict_rank", "--data", str(tmp / "packed_test"), "--ckpt", str(ckd / "rFix" / "last.pt"),
              "--out", str(tmp / f"pred_{mode}.csv"), "--k", "0", "--handicap", mode, "--by-set", "--workers", "0",
              "--cache-dir", str(tmp / "pc")])
    outs[mode] = pr
check("predict_rank --handicap 兩種都成功", all(p.returncode == 0 for p in outs.values()),
      "".join((p.stdout + p.stderr)[-200:] for p in outs.values()))
check("推論印出讓子棋盤數與處理方式", "讓子棋：1 盤（讓先 0 盤），處理方式 fix-actual" in outs["fix-actual"].stdout,
      outs["fix-actual"].stdout[-300:])
check("不同處理方式各自快取", len(list((tmp / "pc").glob("logp_*.npz"))) == 2)
pa = run(["src.predict_rank", "--data", str(tmp / "packed_test"), "--ckpt", str(ckd / "rFix" / "last.pt"),
          "--out", str(tmp / "pred_auto.csv"), "--k", "0", "--by-set", "--workers", "0", "--cache-dir", str(tmp / "pc")])
check("predict_rank 預設照模型訓練時的設定", f"處理方式 fix-{dec.get('color')}" in pa.stdout, pa.stdout[-300:])

print("\n== 官方訓練集 v1.0（沒有 HD[n]）的防呆 ==")
raw10 = tmp / "raw10"
raw10.mkdir()
with (raw10 / "train_3D.csv").open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["player_id", "game_id", "rank", "color", "sgf_content"])
    for i in range(6):
        w.writerow([f"p{i % 3}", f"g_{i:07d}", "3D", "B" if i % 2 else "W", "(;SZ[19];B[pd];W[dp];B[pp];W[dd];B[qf])"])
pk10 = tmp / "packed10"
r = run(["src.sgf_to_packed", "--input", str(raw10), "--out", str(pk10)])
m10 = json.loads((pk10 / "meta.json").read_text(encoding="utf-8")) if r.returncode == 0 else {}
check("v1.0 也能打包，但 meta 記下沒有讓子資訊、並印出提醒",
      r.returncode == 0 and m10.get("has_handicap_info") is False and "v1.1" in r.stdout, (r.stdout + r.stderr)[-300:])
rq = run(["src.sgf_to_packed", "--input", str(raw10), "--out", str(pk10), "--require-handicap-info"])
check("--require-handicap-info：跳過重打包時也會檢查，v1.0 停下來", rq.returncode != 0 and "v1.1" in (rq.stdout + rq.stderr),
      (rq.stdout + rq.stderr)[-300:])
check("v1.1 打包的 meta：has_handicap_info", json.loads((pk / "meta.json").read_text(encoding="utf-8"))
      .get("has_handicap_info") is True)
from src.sgf_to_packed import meta_has_handicap_info  # noqa: E402
check("舊 meta（沒有 has_handicap_info）從讓子數統計推",
      meta_has_handicap_info({"handicap_counts": {"HD0 互先": 5, "HD1 讓先": 0, "HD2-9 讓子": 0}}) is False and
      meta_has_handicap_info({"handicap_counts": {"HD0 互先": 5, "HD1 讓先": 2, "HD2-9 讓子": 0}}) is True)
hm10 = run(["src.handicap", "--data", str(pk10)])
check("讓子棋檢查：v1.0 的資料直接停下來、指向 v1.1", hm10.returncode != 0 and "v1.1" in (hm10.stdout + hm10.stderr),
      (hm10.stdout + hm10.stderr)[-300:])
(pk10 / "handicap.json").write_text("{}", encoding="utf-8")
r = run(["src.sgf_to_packed", "--input", str(raw10), "--out", str(pk10), "--force"])
check("重新打包時刪掉舊的 handicap.json", r.returncode == 0 and not (pk10 / "handicap.json").exists(),
      (r.stdout + r.stderr)[-300:])
fake0 = tmp / "fake0"
run(["src.make_fake_games", "--out", str(fake0), "--games", "400", "--players", "40", "--moves", "30"])
t10 = run(["src.train_rank", "--ckpt", str(ckd / "r10"), "--data", str(fake0)] + common[2:] +
          ["--handicap", "fix", "--handicap-color", "actual"])
check("--handicap fix 但資料沒有任何讓子棋（v1.0）：訓練不開始", t10.returncode != 0 and "v1.1" in (t10.stdout + t10.stderr),
      (t10.stdout + t10.stderr)[-300:])
from types import SimpleNamespace  # noqa: E402
from src.train_rank import check_resume_compat  # noqa: E402
saved = dict(args)
cur = SimpleNamespace(**{k: v for k, v in args.items()})
cur.ckpt = ckd / "rFix"
r_ok = None
try:
    check_resume_compat(saved, cur)
except SystemExit as e:
    r_ok = str(e)
check("同一份資料續訓：放行", r_ok is None and saved.get("data_hd_games", 0) > 0, str(r_ok)[:200])
for name_, sv in (("v2026-10-31 開始練的（沒有記讓子棋盤數）", {k: v for k, v in saved.items() if k != "data_hd_games"}),
                  ("換成另一份資料（盤數不同）", {**saved, "data_hd_games": 0})):
    r_bad = None
    try:
        check_resume_compat(sv, cur)
    except SystemExit as e:
        r_bad = str(e)
    check(f"--handicap fix 續訓、{name_}：停下來要求換目錄", r_bad is not None and "--ckpt" in r_bad, str(r_bad)[:200])
cur_off = SimpleNamespace(**{**vars(cur), "handicap_stones": False, "handicap_color": "label"})
old_args = {k: v for k, v in saved.items() if k not in ("data_hd_games",)}
old_args.update(handicap="off", handicap_stones=False, handicap_color="label")
r_off = None
try:
    check_resume_compat(old_args, cur_off)
except SystemExit as e:
    r_off = str(e)
check("沒處理讓子棋的舊實驗（r06）續訓或重按：不受影響", r_off is None, str(r_off)[:200])

import shutil  # noqa: E402
shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{ok} passed, {len(fail)} failed")
if fail:
    for f in fail:
        print("  -", f)
    sys.exit(1)
