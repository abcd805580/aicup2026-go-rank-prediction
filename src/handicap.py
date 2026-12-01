"""讓子棋檢查（官方 Q&A 2026-10-22，Q13）：判斷 color 欄位在讓子棋裡指的是「棋譜標記」還是「實際顏色」。

官方 Q&A 說讓子棋（HD[2]～HD[9]，約 3%）的 B/W 標記與實際相反、讓子石沒有記錄，
但「color 欄位要不要一起對調」那一句留著兩個選項沒定案。這件事決定讓子棋裡要取哪一位玩家的手：
選錯就是拿對手（差好幾級）的手來判斷這位玩家。這裡用資料自己回答：

1. 不用模型（主要證據）：讓先（HD1）的棋譜標記和實際一致，弱的一方執黑，所以「color 欄位是 B 的比例」
   會隨等級往下掉。讓子棋（HD≥2）裡也是弱的一方實際執黑：
     * color 欄位是「實際顏色」→ B 的比例同樣隨等級往下掉（和 HD1 同方向）
     * color 欄位是「棋譜標記」→ 標記 B 的其實是白棋（強的一方），B 的比例隨等級往上升（和 HD1 反方向）
2. 有模型時（佐證）：在驗證玩家的讓子棋上，用四種處理方式各量一次單盤分數，看哪一種選到的手最像這位玩家。

結果寫到 <data>/handicap.json：
  color        "label" 或 "actual"（訓練 --handicap-color auto 會讀這個）
  legacy_infer 舊模型（訓練時沒處理讓子棋，例如 r06）推論時最好的處理方式

    python -m src.handicap --data /content/data/train \\
        --ckpt .../checkpoints/r06_policy_ch192_b10_k8_sym8_180k/last.pt --copy-to .../packed/train
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from src.rank_metric import LEVEL_ORDER

DECISION_FILE = "handicap.json"
# 用模型判斷時，兩邊「真實等級的平均 log 機率」至少要差這麼多才算數。
# 取到對手的手時，對手和這位玩家差好幾級（讓 n 子 ≈ 差 n 級），差距應該遠大於這個值。
MODEL_MARGIN = 0.05


# ---------------------------------------------------------------------------
# 設定的解析（訓練、評估、推論共用）

def hd_share(hd) -> dict:
    hd = np.asarray(hd)
    return {"HD0": round(float(np.mean(hd == 0)), 4), "HD1": round(float(np.mean(hd == 1)), 4),
            "HD2+": round(float(np.mean(hd >= 2)), 4)}


def has_handicap_info(hd) -> bool:
    """官方訓練集 v1.0 沒有 HD[n]（全部讀成 0）；v1.1 起約 17% 讓先、3.6% 讓子。"""
    return bool((np.asarray(hd) >= 1).any())


def _raw_decision(data_dir) -> dict | None:
    p = Path(data_dir) / DECISION_FILE
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def decision_is_stale(dec: dict, data_dir) -> bool:
    """handicap.json 是不是用「另一份資料」算的（例如 v1.0 打包時跑的檢查，之後換成 v1.1）。"""
    hp = Path(data_dir) / "hd.npy"
    if not hp.exists():
        return False
    share = hd_share(np.load(hp))
    old = dec.get("hd_share")
    return not isinstance(old, dict) or any(abs(float(old.get(k, -1)) - v) > 1e-3 for k, v in share.items())


def read_decision(data_dir) -> dict | None:
    """讀 handicap.json；如果它是用另一份資料算的（讓子比例對不上），當作沒有。"""
    dec = _raw_decision(data_dir)
    if dec is None or decision_is_stale(dec, data_dir):
        return None
    return dec


def resolve_train(stones: bool, color: str, data_dir) -> tuple[bool, str]:
    """訓練：--handicap-color auto 讀 handicap.json。"""
    if color != "auto":
        return bool(stones), color
    raw = _raw_decision(data_dir)
    if raw is not None and decision_is_stale(raw, data_dir):
        raise SystemExit(f"{Path(data_dir) / DECISION_FILE} 是用舊的資料算的（讓子比例和現在的 hd.npy 對不上，"
                         "通常是換成官方 v1.1 重新打包之後）：請重跑讓子棋檢查（notebook 第 6.0 節）")
    dec = read_decision(data_dir)
    if not dec or dec.get("color") not in ("label", "actual"):
        raise SystemExit(f"--handicap-color auto 需要 {Path(data_dir) / DECISION_FILE}："
                         "請先跑讓子棋檢查（python -m src.handicap --data ...，notebook 第 6.0 節）")
    return bool(stones), dec["color"]


def model_mode(args: dict) -> str:
    """checkpoint 訓練時用的處理方式（舊 checkpoint 沒有這兩個參數 = off）。"""
    from src.packed_dataset import handicap_mode
    return handicap_mode(bool(args.get("handicap_stones", False)), args.get("handicap_color", "label") or "label")


def inference_mode(ckpt_args: list[dict], data_dir=None, override: str = "auto") -> tuple[str, str]:
    """推論時用哪一種處理方式，回傳 (mode, 理由)。

    override 不是 auto 就照它。否則：有任何一個模型訓練時補過讓子石 → 用它的設定；
    全部是舊模型 → 用 handicap.json 的 legacy_infer（讓子棋檢查量出來對舊模型最好的方式）；都沒有就 off。
    """
    if override != "auto":
        return override, "指定"
    modes = [model_mode(a) for a in ckpt_args]
    fixed = [m for m in modes if m.startswith("fix")]
    if fixed:
        return fixed[-1], "模型訓練時的設定"
    dec = read_decision(data_dir) if data_dir is not None else None
    if dec and dec.get("legacy_infer"):
        return dec["legacy_infer"], "讓子棋檢查對舊模型的建議"
    return "off", "舊模型預設"


# ---------------------------------------------------------------------------
# 證據一：不用模型

def color_trend(labels, tcolor, hd) -> dict:
    """各等級「color 欄位是 B」的比例，分讓先（HD1）與讓子（HD≥2），以及隨等級變化的斜率。"""
    labels, tcolor, hd = np.asarray(labels), np.asarray(tcolor), np.asarray(hd)
    ok = (labels >= 0) & (tcolor > 0)
    out = {}
    for name, sel in (("HD0", hd == 0), ("HD1", hd == 1), ("HD2+", hd >= 2)):
        rows = []
        for lv in range(len(LEVEL_ORDER)):
            m = ok & sel & (labels == lv)
            rows.append((int(m.sum()), float((tcolor[m] == 1).mean()) if m.any() else float("nan")))
        n = np.array([r[0] for r in rows], float)
        f = np.array([r[1] for r in rows], float)
        good = n >= 20
        slope = float(np.polyfit(np.arange(len(rows))[good], f[good], 1, w=np.sqrt(n[good]))[0]) \
            if good.sum() >= 3 else float("nan")
        out[name] = {"n": [int(x) for x in n], "frac_B": [None if np.isnan(x) else round(x, 4) for x in f],
                     "slope": None if np.isnan(slope) else round(slope, 5)}
    return out


def _ends(t: dict, min_n: int = 200):
    """最弱一級減最強一級的「color 是 B 的比例」（兩端的盤數都夠才算）。"""
    n, f = t["n"], t["frac_B"]
    if n[0] < min_n or n[-1] < min_n or f[0] is None or f[-1] is None:
        return None
    return f[0] - f[-1]


def decide_from_trend(trend: dict, min_slope: float = 0.005, min_end: float = 0.03) -> tuple[str | None, str]:
    """兩種量法都要同意才判斷：

    1. 斜率：HD≥2 的斜率和 HD1 同方向 → actual；反方向 → label
    2. 兩端：最弱（D）減最強（6D）的差，HD≥2 和 HD1 同號 → actual；反號 → label
       （官方 v1.1 實測中間幾級不單調，兩端最不受「對手是誰」影響）
    太平、資料不夠或兩種量法不一致 → None（交給模型的證據）。
    """
    s1, s2 = trend["HD1"]["slope"], trend["HD2+"]["slope"]
    if s1 is None or s2 is None:
        return None, "讓先或讓子棋太少，無法判斷"
    if abs(s1) < min_slope or abs(s2) < min_slope:
        return None, f"斜率太平（HD1 {s1:+.4f}、HD≥2 {s2:+.4f}），無法判斷"
    by_slope = "actual" if np.sign(s1) == np.sign(s2) else "label"
    e1, e2 = _ends(trend["HD1"]), _ends(trend["HD2+"])
    txt = f"斜率 HD1 {s1:+.4f}、HD≥2 {s2:+.4f}"
    if e1 is None or e2 is None or abs(e1) < min_end or abs(e2) < min_end:
        return None, txt + "；兩端（最弱−最強）的差太小或盤數不夠，無法確認"
    by_end = "actual" if np.sign(e1) == np.sign(e2) else "label"
    txt += f"；兩端（最弱−最強）HD1 {e1:+.3f}、HD≥2 {e2:+.3f}"
    if by_slope != by_end:
        return None, txt + f" → 斜率說 {by_slope}、兩端說 {by_end}，不一致"
    if by_slope == "actual":
        return "actual", txt + " → 都和讓先同方向 → color 欄位是實際顏色"
    return "label", txt + " → 都和讓先反方向 → color 欄位對應棋譜標記"


# ---------------------------------------------------------------------------
# 證據二：用模型

def model_check(ckpt: Path, data: Path, n_train: int, batch_games: int, workers: int) -> dict:
    import torch

    from src.eval_rank import infer_val
    from src.infer_utils import load_models
    from src.packed_dataset import HANDICAP_MODES, PackedGoGames, split_by_player_stratified
    from src.rank_metric import summarize_logp

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models, cks = load_models([ckpt], device)
    tr = cks[0].get("args", {})
    base = PackedGoGames(data, k=24, min_ply=int(tr.get("min_ply", 10)), max_ply=tr.get("max_ply"))
    _, val_idx = split_by_player_stratified(base.set_id, base.labels, int(tr.get("val_players_per_rank", 20)),
                                            int(tr.get("val_games_per_player", 30)), seed=int(tr.get("seed", 0)))
    out = {}
    groups = [("驗證玩家", val_idx[base.hd[val_idx] >= 2])]
    if n_train > 0:
        rest = np.setdiff1d(np.nonzero(base.hd >= 2)[0], val_idx)
        rng = np.random.default_rng(0)
        groups.append(("訓練玩家（抽樣）", np.sort(rng.choice(rest, min(n_train, rest.size), replace=False))
                       if rest.size else rest))
    for name, idx in groups:
        if idx.size == 0:
            continue
        res = {}
        for mode in HANDICAP_MODES:
            lps, y, g = infer_val(models, base.with_handicap(mode), idx, 24, ["none"], 7, device,
                                  batch_games, workers)
            lp = lps["none"]
            s = summarize_logp(lp, y)
            res[mode] = {"score_bayes": round(float(s["score_bayes"]), 4),
                         "logp_true": round(float(lp[np.arange(len(y)), y].mean()), 4)}
        out[name] = {"games": int(idx.size), "modes": res}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="讓子棋檢查：color 欄位對應棋譜標記還是實際顏色")
    ap.add_argument("--data", required=True, type=Path, help="packed 訓練資料（要有 hd.npy）")
    ap.add_argument("--ckpt", type=Path, default=None, help="（選用）用這個模型量四種處理方式，例如 r06 的 last.pt")
    ap.add_argument("--train-games", type=int, default=3000, help="另外抽多少盤訓練玩家的讓子棋一起量")
    ap.add_argument("--batch-games", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--copy-to", type=Path, default=None, help="結果另外複製一份到這個資料夾（例如 Drive 上的 packed/train）")
    a = ap.parse_args(argv)

    hd_path = a.data / "hd.npy"
    if not hd_path.exists():
        raise SystemExit(f"{a.data} 沒有 hd.npy：請先用 v2026-10-23 以後的程式重新打包（notebook 第 3 節）")
    labels = np.load(a.data / "labels.npy")
    tcolor = np.load(a.data / "target_color.npy")
    hd = np.load(hd_path)
    n = len(hd)
    print(f"讓子數分布（{n:,} 盤）：互先 HD0 {np.mean(hd == 0):.1%} · 讓先 HD1 {np.mean(hd == 1):.1%} · "
          f"讓子 HD2~9 {np.mean(hd >= 2):.1%}（官方 v1.1 實測：79.3% / 17.1% / 3.6%）")
    if not has_handicap_info(hd):
        raise SystemExit("這份資料沒有任何讓先／讓子棋（HD 全是 0）：這是官方訓練集 v1.0（沒有 HD[n]）打包的。\n"
                         "請下載 v1.1 重新打包（notebook 第 3 節會自動做），再跑這一格。")

    trend = color_trend(labels, tcolor, hd)
    print("\n【證據一】各等級 color 欄位是 B 的比例（不用模型）")
    print("等級    " + "".join(f"{x:>7}" for x in LEVEL_ORDER) + "    斜率")
    for name in ("HD0", "HD1", "HD2+"):
        t = trend[name]
        fr = "".join(f"{x:>7.3f}" if x is not None else f"{'-':>7}" for x in t["frac_B"])
        sl = f"{t['slope']:+.4f}" if t["slope"] is not None else "-"
        print(f"{name:<6}{fr}    {sl}")
    print("盤數  " + "  ".join(f"HD2+ {LEVEL_ORDER[i]}:{c}" for i, c in enumerate(trend["HD2+"]["n"])))
    decision, why = decide_from_trend(trend)
    print(f"\n判斷：{why}")

    result = {"color": decision, "reason": why, "trend": trend, "hd_share": hd_share(hd)}

    if a.ckpt is not None:
        print(f"\n【證據二】用 {a.ckpt.parent.name} 量讓子棋的單盤分數（k=24、不轉）")
        mc = model_check(a.ckpt, a.data, a.train_games, a.batch_games, a.workers)
        result["model_check"] = {"ckpt": str(a.ckpt), **mc}
        print("單盤bayes  真實等級的平均log機率  處理方式")
        for name, r in mc.items():
            print(f"-- {name}（{r['games']} 盤）")
            for mode, m in r["modes"].items():
                print(f"{m['score_bayes']:>9.4f}  {m['logp_true']:>21.4f}  {mode}")
        primary = next(iter(mc.values()), None)
        if primary:
            modes = primary["modes"]
            # 判斷顏色只比「補子」的兩種（fix-label vs fix-actual）。不補子的 off／flip 有偏差：
            # 舊模型訓練時就是用 off 看這些讓子棋（v2026-11-04 實測 r06：off 在驗證玩家 -2.42、訓練玩家 -2.19，
            # 比補子的兩種都高），off 是它看慣的輸入，不管 color 欄位真正的意思，off 都會占便宜。
            by_color = {c: modes[f"fix-{c}"]["logp_true"] for c in ("label", "actual")}
            model_color = max(by_color, key=by_color.get)
            margin = abs(by_color["label"] - by_color["actual"])
            clear = margin >= MODEL_MARGIN
            print(f"\n模型的判斷（只比補子的兩種）：選 {model_color} 那一邊的手，真實等級的機率比較高"
                  f"（fix-label {by_color['label']:.4f} vs fix-actual {by_color['actual']:.4f}，差 {margin:.4f}"
                  + ("" if clear else f"，小於 {MODEL_MARGIN}，不足以判斷") + "）")
            if decision is None and clear:
                decision = model_color
                result["color"] = decision
                result["reason"] = why + f"；改用模型的判斷 → {decision}"
            elif decision is None:
                pass
            elif clear and decision != model_color:
                print("  注意：兩種證據不一致——以不用模型的那一個為準，請把這段輸出貼給我確認")
            # 舊模型（沒處理讓子棋）推論時要的是分數，不是「哪個解讀才對」：四種裡取單盤分數最高的
            # （通常就是它訓練時用的 off）。官方測試題沒有讓子棋（HD≥2），這一項只影響本機驗證。
            result["legacy_infer"] = max(modes, key=lambda m: (modes[m]["score_bayes"], modes[m]["logp_true"]))
            print(f"舊模型推論時用：{result['legacy_infer']}（四種處理方式裡單盤分數最高的）")

    if result["color"] is None:
        result["color"] = "label"
        result["reason"] += "；沒有足夠證據，維持原本的做法（label）"
        print("\n沒有足夠證據判斷，維持原本的做法（label）")
    print(f"\n結論：color 欄位 = {result['color']}；之後訓練用 --handicap fix --handicap-color auto 會照這個")
    out = a.data / DECISION_FILE
    out.write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {out}")
    if a.copy_to is not None:
        a.copy_to.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out, a.copy_to / DECISION_FILE)
        print(f"也複製到 {a.copy_to / DECISION_FILE}")


if __name__ == "__main__":
    main()
