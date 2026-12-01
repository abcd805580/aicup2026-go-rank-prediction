"""決定要交哪一份：在驗證玩家上比較「哪個模型（或哪幾個一起）× 推論設定」，結果寫成一個 json，第 8 節直接照用。

為什麼不直接看訓練 log 的 best？
  * best.pt 是在「同一組固定取樣」上挑出來的最高分，用同一組取樣再量一次一定偏高
    （r05：best 0.6049，最後 5 次平均只有 0.5891）。這裡一律換一組取樣重新量。
  * 訓練 eval 的題目盤數是 5~20 均勻抽；這裡照官方測試題的盤數分布出題（5／10／15／20 盤各 1/4）。
  * 預設用 last.pt：學習率退火到 0 的最後模型，沒有被驗證分數挑過，比較不會偏高。
  * 官方測試題沒有讓子棋（HD≥2），驗證也先拿掉這些棋譜（v2026-11-04c；--keep-handicap-games 保留）。

  python -m src.choose_submission --data /content/data/train \\
      --ckpt-dir /content/drive/MyDrive/比賽/AICUP2026_Go/checkpoints \\
      --candidates r05_policy_ch192_b10_k8_sym8 r04_policy_ch128_b8_k8_sym8+r05_policy_ch192_b10_k8_sym8 \\
      --k 24 0 --tta d4 --out .../checkpoints/submission_choice.json

--candidates 每一項是一個候選：一個實驗名 = 單一模型；用 + 連起來 = ensemble。
--k 0 = 這位玩家在每盤下的每一手都用（v2026-10-23）。
「練完了沒」看 last.pt 的步數；--which best 也照這個判斷（best.pt 的步數本來就比較少）。
算過的組合存在 checkpoints/choose_cache.json，重跑只算新的。
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from src import CODE_VERSION
from src.eval_rank import EVAL_VERSION, SPLIT_ARGS, k_text, pick_best, predict_args, run_fresh
from src.handicap import inference_mode
from src.infer_utils import TTA_CHOICES, ckpt_signature, load_models
from src.packed_dataset import HANDICAP_MODES, PackedGoGames, split_by_player_stratified
from src.step_cache import atomic_write_json, read_stamp
from src.train_rank import load_ckpt


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="在驗證玩家上比較候選模型與推論設定，寫出要交的設定")
    ap.add_argument("--data", required=True, type=Path, help="packed 訓練資料（和訓練時同一份）")
    ap.add_argument("--ckpt-dir", required=True, type=Path, help="checkpoints 資料夾（底下是各實驗）")
    ap.add_argument("--candidates", required=True, nargs="+",
                    help="候選：實驗名；多個實驗用 + 連起來 = ensemble")
    ap.add_argument("--which", nargs="+", choices=["last", "best"], default=["last"],
                    help="用哪個 checkpoint（預設 last.pt；best.pt 偏高，只建議拿來對照）")
    ap.add_argument("--k", type=int, nargs="+", default=[24, 0], help="每盤取幾手；0 = 每一手都用")
    ap.add_argument("--tta", nargs="+", choices=list(TTA_CHOICES), default=["d4"])
    ap.add_argument("--allow-unfinished", action="store_true", help="也比較還沒練完的實驗")
    ap.add_argument("--handicap", choices=["auto", *HANDICAP_MODES], default="auto",
                    help="讓子棋處理方式；auto = 候選模型訓練時的設定，舊模型看讓子棋檢查（handicap.json）的建議")
    ap.add_argument("--batch-games", type=int, default=96)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=Path, default=None, help="預設 <ckpt-dir>/submission_choice.json")
    ap.add_argument("--keep-handicap-games", action="store_true",
                    help="驗證也保留讓子棋（HD≥2）。預設拿掉：官方 10/30 測試題沒有讓子棋")
    ap.add_argument("--force", action="store_true", help="忽略快取，全部重算")
    return ap.parse_args(argv)


def resolve(ckpt_dir: Path, cand: str, which: str):
    runs = [r for r in cand.split("+") if r]
    return runs, [ckpt_dir / r / f"{which}.pt" for r in runs]


def run_finished(ckpt_dir: Path, run: str, _cache={}) -> bool:
    """實驗練完了沒有：看 last.pt 的步數（best.pt 的步數本來就可能比總步數少，不能拿來判斷）。"""
    key = str(ckpt_dir / run)
    if key not in _cache:
        last = ckpt_dir / run / "last.pt"
        if not last.exists():
            _cache[key] = False
        else:
            ck = load_ckpt(last, "cpu")
            _cache[key] = int(ck.get("step", 0)) >= int(ck.get("args", {}).get("steps", 0))
            del ck
    return _cache[key]


def main(argv=None):
    a = parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_path = a.out or a.ckpt_dir / "submission_choice.json"
    cache_path = a.ckpt_dir / "choose_cache.json"

    # ---- 整理候選：檔案要在、要練完、驗證集切法要一樣 ----
    plans = []
    ref_args = None
    for cand in dict.fromkeys(a.candidates):
        for which in a.which:
            runs, paths = resolve(a.ckpt_dir, cand, which)
            missing = [str(p) for p in paths if not p.exists()]
            if missing:
                print(f"略過 {cand}（{which}）：找不到 {', '.join(missing)}")
                continue
            info = [load_ckpt(p, "cpu") for p in paths]
            unfinished = [r for r in runs if not run_finished(a.ckpt_dir, r)]
            if unfinished and not a.allow_unfinished:
                print(f"略過 {cand}（{which}）：{', '.join(unfinished)} 還沒練完（加 --allow-unfinished 才比較）")
                continue
            for r, ck in zip(runs, info):
                tr = ck.get("args", {})
                if tr.get("no_group_split"):
                    raise SystemExit(f"{r} 訓練時沒有按玩家切驗證集，無法用驗證玩家比較")
                if ref_args is None:
                    ref_args = tr
                diff = [k for k in SPLIT_ARGS if str(tr.get(k)) != str(ref_args.get(k))]
                if diff:
                    raise SystemExit(f"{r} 的驗證集切法和其他候選不同（{diff}），不能放在一起比較")
            hmode, _ = inference_mode([ck.get("args", {}) for ck in info], a.data, a.handicap)
            del info
            plans.append((cand, which, runs, paths, hmode))
    if not plans:
        raise SystemExit("沒有可以比較的候選（檔案不在或都還沒練完）")

    seed = int(ref_args.get("seed", 0))
    base = PackedGoGames(a.data, k=8, min_ply=int(ref_args.get("min_ply", 10)),
                         max_ply=ref_args.get("max_ply"))
    _, val_idx = split_by_player_stratified(base.set_id, base.labels,
                                            int(ref_args.get("val_players_per_rank", 20)),
                                            int(ref_args.get("val_games_per_player", 30)), seed=seed)
    print(f"驗證玩家 {len(np.unique(base.set_id[val_idx]))} 位 / {len(val_idx)} 盤（和訓練時同一批）")
    drop_hd2 = base.has_hd and not a.keep_handicap_games
    n_h = int((base.hd[val_idx] >= 2).sum()) if drop_hd2 else 0
    if drop_hd2:
        val_idx = val_idx[base.hd[val_idx] < 2]
        print(f"官方測試題沒有讓子棋（HD≥2）→ 驗證也拿掉這 {n_h} 盤，剩 {len(val_idx)} 盤"
              "（要保留加 --keep-handicap-games）")
    data_fp = (read_stamp(a.data) or {}).get("fingerprint")

    cache = {}
    if cache_path.exists() and not a.force:
        try:
            cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            cache = {}

    rows = []
    t0 = time.time()
    if any(p[4] != "off" for p in plans) and not base.has_hd:
        raise SystemExit(f"讓子棋處理需要 {a.data}/hd.npy：請用 v2026-10-23 以後的程式重新打包")
    for cand, which, runs, paths, hmode in plans:
        sig = json.dumps({"ckpts": [ckpt_signature(p) for p in paths], "data": data_fp,
                          "v": EVAL_VERSION, "batch": a.batch_games, "handicap": hmode,
                          **({"val": f"no-hd2:{len(val_idx)}"} if n_h else {})}, sort_keys=True)
        entry = cache.get(sig, {})
        todo = [(k, t) for k in a.k for t in a.tta if f"k={k}|{t}" not in entry]
        if todo:
            models, _ = load_models(paths, device)
            for k in sorted({k for k, _ in todo}):
                ttas = [t for kk, t in todo if kk == k]
                r = run_fresh(models, base.with_handicap(hmode), val_idx, k, ttas, seed, device,
                              a.batch_games, a.workers)
                for t, m in r.items():
                    entry[f"k={k}|{t}"] = m
                cache[sig] = entry
                atomic_write_json(cache_path, cache)
                print(f"  {cand}（{which}）{k_text(k)} 完成（{time.time() - t0:.0f}s）")
            del models
            if device.type == "cuda":
                torch.cuda.empty_cache()
        for k in a.k:
            for t in a.tta:
                m = entry[f"k={k}|{t}"]
                rows.append({"candidate": cand, "runs": runs, "which": which, "handicap": hmode,
                             "ckpts": [str(p) for p in paths], "k": k, "tta": t,
                             "tau": m["tau"], "beta": m["beta"], "use_cal": m["use_cal"],
                             "cal_gain": m.get("cal_gain"), "cal_gain_se": m.get("cal_gain_se"),
                             "q_final": m["q_final"], "q_test": m["q_test"], "q_test_cal": m["q_test_cal"],
                             "q_uniform": m["q_uniform"], "score_bayes": m["score_bayes"]})

    # ---- 結果表（數字放前面，中文欄位才不會擠歪）----
    rows.sort(key=lambda r: (-r["q_final"], -r["score_bayes"]))
    print("\n換一組取樣、題目盤數照公開測試集分布（每位玩家 80 題取平均）")
    print("測試分布模擬題  單盤bayes  模擬題(均勻)  校準的進步±標準誤  聚合 τ/β  設定")
    print("-" * 90)
    # 實驗名很長，表格裡用開頭的代號（r05、r06…）；代號撞名時才用全名
    allruns = sorted({x for r in rows for x in r["runs"]})
    shorts = {x: x.split("_")[0] for x in allruns}
    if len(set(shorts.values())) < len(allruns):
        shorts = {x: x for x in allruns}
    for r in rows:
        agg = f"{r['tau']:g}/{r['beta']:g}" if r["use_cal"] else "不校準"
        name = "+".join(shorts[x] for x in r["runs"])
        label = (f"{name}（{r['which']}）{k_text(r['k'])}" + (" + TTA" if r["tta"] == "d4" else "")
                 + (f"｜讓子 {r['handicap']}" if r.get("handicap", "off") != "off" else ""))
        gain = (f"{r['cal_gain']:+.4f}±{r['cal_gain_se']:.4f}" if r.get("cal_gain") is not None else "")
        print(f"{r['q_final']:>13.4f}  {r['score_bayes']:>9.4f}  {r['q_uniform']:>12.4f}  {gain:>17}  {agg:<8}  {label}")

    best = pick_best([(r["q_final"], r["score_bayes"], i, r["k"], r["tta"], r["tau"], r["beta"])
                      for i, r in enumerate(rows)])
    choice = dict(rows[best[2]])
    choice.update({"chosen_at": datetime.now().isoformat(timespec="seconds"),
                   "code_version": CODE_VERSION, "val_without_hd2": bool(drop_hd2),
                   "rule": "測試分布模擬題（採用校準時是交叉驗證分數）在最高分 0.005 以內視為一樣好，其中取單盤分數最高的",
                   "table": rows})
    atomic_write_json(out_path, choice)
    print(f"\n要交的設定：{choice['candidate']}（{choice['which']}.pt）"
          f" {predict_args(choice['k'], choice['tta'], choice['tau'], choice['beta'])}"
          f" --handicap {choice.get('handicap', 'off')}")
    print(f"  測試分布模擬題 {choice['q_final']:.4f}、單盤 {choice['score_bayes']:.4f}")
    print(f"  挑法：{choice['rule']}")
    print(f"已寫入 {out_path}（第 8 節 8-B 會直接照這個檔推論）")


if __name__ == "__main__":
    main()
