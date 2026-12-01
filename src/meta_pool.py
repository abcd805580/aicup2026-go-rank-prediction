"""v2026-11-18b：保留＋驗證玩家合併、整條流程都在折內學的階層模型（notebook 第 26 節，只用 CPU）。

為什麼（docs/breakthrough/README.md 第 4c 節，腳本在 docs/breakthrough/cpu16/lab6、7、9、10）：
  * A（v2026-11-16b）只在 788 位保留玩家上學參數，197 位驗證玩家只拿來比；兩批都是主幹沒看過的玩家，
    最後一版可以全部 985 位一起學（玩家 60% → 80% 約 +0.0012，所以 80% → 100% 約 +0.0005～0.001）。
  * 每盤證據 likc 依「這一手難不難」（各等級 policy 熵的平均，三等分；src.move_extra）分三組、各自一個權重：
    對手的難手權重最大（四個主幹都是簡單／中等／困難 ≈ 0.7／1.9／2.6），合併 5 折 +0.0018 ± 0.0015。
  * 每位玩家抽題用幾個種子合在一起學（抽題的雜訊小一點，+0.0004）。

整條流程（每一折、以及最後在全部玩家上，都照這個順序學）：
  每個主幹的每盤合併權重（沿用它 meta_tied_choice.json 挑到的證據種類與 β；--likc-bins 時 likc 換成三組；權重重學）
  → 各主幹每盤 T/O 平均 → 階層模型（robust：對手證據可能沒資訊）→ 7 個純量的等級平移 → 貝氏決策。

和「A 的配方」（同樣的折、同樣在折內學、證據種類不變、只用一個抽題種子）配對比較：
按玩家 5 折，每位測試玩家 80 題（和學的那批不同種子）。進步超過 --min-gain 才寫 submission（--write-anyway 例外）。
再和目前交的那一份（--baseline-mm，參數原樣重現）逐題比，印出改了幾題。

  python -m src.meta_pool --evidence FIT CHOICE VAL PUB PRIV（每個主幹一組）... --likc-bins --question-seeds 1 11 21 \\
      --baseline-mm meta/mm_k4_robust/mm_choice.json --out meta/pool_k4 --submission predictions/xxx.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from src.meta_blend import test_questions
from src.meta_matchmaking import (K, decide, fit_model, load_evidence, logits, mm_apply, model_from_params, pack,
                                  prev_evidence)
from src.meta_shift import SCALARS, game_scalars, shift_bases
from src.meta_strength import apply, fit_theta
from src.meta_tied import channels, fit_weights, per_player_se, question_tensor, same_games, score
from src.move_extra import EXTRA
from src.rank_metric import LEVEL_ORDER, make_questions

USE = list(range(len(SCALARS)))
TAGS = ("fit", "val", "pub", "priv")
BINS = [f"{s}_likc_we{e}" for s in "to" for e in range(3)]
LEARNED = ["t_likw", "o_likw"]


def extra_path(feats_path) -> Path:
    """feats_<tag>__<主幹>.npz → 同一個資料夾的 extra_<tag>__<主幹>.npz（src.move_extra 的輸出）。"""
    p = Path(feats_path)
    if not p.name.startswith("feats_"):
        raise SystemExit(f"{p.name}：特徵檔名要是 feats_<tag>__<主幹>.npz，才找得到對應的 extra_ 檔")
    return p.with_name("extra_" + p.name[len("feats_"):])


def ext_channels(z, ze) -> tuple[np.ndarray, list[str]]:
    """原本的 18 種證據 + move_extra 的 18 種（每一方 9 種），每種在 10 個等級之間減掉平均。"""
    F, cn = channels(z)
    if not np.array_equal(np.asarray(z["games"]), np.asarray(ze["games"])):
        raise SystemExit("extra_ 檔和特徵檔的盤不一樣（要是同一個 tag、同一個主幹）")
    col = {str(n): i for i, n in enumerate(ze["names"])}
    X = np.asarray(ze["X"], np.float64)
    out, en = [], []
    for s in "to":
        for c in EXTRA:
            B = np.stack([X[:, col[f"{s}_{c}_{k}"]] for k in range(K)], 1)
            out.append(B - B.mean(1, keepdims=True))
            en.append(f"{s}_{c}")
    return np.concatenate([F, np.stack(out, 2)], 2), list(cn) + en


def wanted(choice: dict, likc_bins: bool, learned: bool = False) -> list[str]:
    ch = list(choice["best"]["weights"])
    if likc_bins or learned:
        if "t_likc" not in ch or "o_likc" not in ch:
            raise SystemExit("--likc-bins／--likc-learned：這個主幹挑到的證據種類沒有 likc，沒有東西可以換")
        ch = [c for c in ch if c[2:] != "likc"] + (LEARNED if learned else BINS)
    return ch


def likw_path(feats_path) -> Path:
    """feats_holdout__<主幹>.npz → 同一個資料夾的 likw__<主幹>.npz（src.move_weight 的輸出）。"""
    p = Path(feats_path)
    if "__" not in p.name:
        raise SystemExit(f"{p.name}：特徵檔名要是 feats_<tag>__<主幹>.npz")
    return p.with_name("likw__" + p.name.split("__", 1)[1])


def pool_arrays(zf, zv) -> dict:
    """保留＋驗證玩家合併後的玩家、標籤、讓先、來源（0 保留、1 驗證）。"""
    if np.isin(np.unique(zf["player"]), np.unique(zv["player"])).any():
        raise SystemExit("保留玩家和驗證玩家有重疊")
    return dict(player=np.concatenate([zf["player"], zv["player"]]),
                y=np.concatenate([zf["y"], zv["y"]]).astype(int),
                hd=np.concatenate([hd_of(zf), hd_of(zv)]),
                src=np.concatenate([np.zeros(len(zf["y"]), int), np.ones(len(zv["y"]), int)]))


def cv_folds(pool, folds: int = 5):
    """合併 5 折的測試題（每位 80 題、種子 2）與每位玩家屬於哪一折（沒有測試題的玩家不在任何一折、永遠是訓練玩家）。
    src.move_weight 也用這個，兩邊的折才會一樣。"""
    qt, labt, pqt = questions(pool, 80, 2)
    up = np.unique(pqt)
    f = {int(p): i % folds for i, p in enumerate(np.random.default_rng(0).permutation(up))}
    return qt, labt, pqt, f


def hd_of(z) -> np.ndarray:
    names = [str(n) for n in z["names"]]
    X = np.asarray(z["X"], np.float64)
    return (X[:, names.index("hd1")] > 0.5) * np.where(X[:, names.index("black")] > 0.5, 1.0, -1.0)


def learned_channels(F, cn, L):
    """原本的 18 種 + 學出來的每一手加權 likc（目標、對手各一種；每種在 10 個等級之間平均為 0）。L: (盤, 10, 2)。"""
    L = np.asarray(L, np.float64)
    L = L - L.mean(1, keepdims=True)
    return np.concatenate([F, L], 2), list(cn) + LEARNED


def load_members(ev, likc_bins: bool, learned: bool = False, folds: int = 5) -> tuple[list, dict]:
    """每個主幹：四份資料的證據張量（盤, 10, 種類；除以保留玩家上的標準差）、要用的種類；共用：保留＋驗證的玩家、標籤、讓先。
    learned=True：likc 換成 src.move_weight 學的每一手加權（likw__<主幹>.npz）；合併 5 折時每一折用那一折自己學的版本（Fp_fold）。"""
    if likc_bins and learned:
        raise SystemExit("--likc-bins 和 --likc-learned 只能選一個")
    mem, base = [], None
    for choice, paths in ev:
        zs = {t: np.load(paths[t]) for t in TAGS}
        Fs, cn, lw = {}, None, None
        if learned:
            lp_ = likw_path(paths["fit"])
            if not lp_.exists():
                raise SystemExit(f"找不到 {lp_}（先跑 src.move_weight，notebook 27.1）")
            lw = np.load(lp_)
            ng = len(zs["fit"]["y"])
            if not (np.array_equal(lw["pool_games"], np.concatenate([zs["fit"]["games"], zs["val"]["games"]]))
                    and np.array_equal(lw["pub_games"], zs["pub"]["games"]) and np.array_equal(lw["priv_games"], zs["priv"]["games"])):
                raise SystemExit(f"{lp_.name} 的盤和特徵檔不一樣")
            if int(lw["folds"]) != folds:
                raise SystemExit(f"{lp_.name} 是 {int(lw['folds'])} 折學的，這次 --folds {folds}")
        for t in TAGS:
            if learned:
                L = {"fit": lw["pool_all"][:ng], "val": lw["pool_all"][ng:], "pub": lw["pub_all"], "priv": lw["priv_all"]}[t]
                F0, c0 = channels(zs[t])
                Fs[t], cn = learned_channels(F0, c0, L)
            elif likc_bins:
                ep = extra_path(paths[t])
                if not ep.exists():
                    raise SystemExit(f"找不到 {ep}（先跑 src.move_extra，notebook 25.1）")
                Fs[t], cn = ext_channels(zs[t], np.load(ep))
            else:
                Fs[t], cn = channels(zs[t])
        sd = Fs["fit"].reshape(-1, Fs["fit"].shape[2]).std(0) + 1e-12
        want = wanted(choice, likc_bins, learned)
        miss = [c for c in want if c not in cn]
        if miss:
            raise SystemExit(f"證據種類 {miss} 不存在")
        m = dict(F={t: Fs[t] / sd for t in TAGS}, cn=cn, use=[cn.index(c) for c in want], beta=choice["best"]["beta"],
                 G={t: game_scalars(zs[t]) for t in TAGS}, z=zs, sd=sd)
        if learned:
            Fbase = np.concatenate([channels(zs["fit"])[0], channels(zs["val"])[0]])
            m["Fp_fold"] = [learned_channels(Fbase, [], lw[f"pool_k{k}"])[0] / sd for k in range(folds)]
            m["fold_players"], m["fold_of"] = np.asarray(lw["fold_players"]), np.asarray(lw["fold_of"])
        mem.append(m)
        if base is None:
            base = zs
        else:
            for t in ("fit", "val"):
                same_games(base[t], zs[t], f"--evidence 的 {t} 特徵")
            for t in ("pub", "priv"):
                if not (np.array_equal(base[t]["player"], zs[t]["player"]) and np.array_equal(base[t]["set_keys"], zs[t]["set_keys"])):
                    raise SystemExit(f"--evidence 的 {t} 特徵不是同一批題目")
    pool = pool_arrays(base["fit"], base["val"])
    if learned:
        _, _, _, f = cv_folds(pool, folds)
        for m in mem:
            if dict(zip(m["fold_players"].tolist(), m["fold_of"].tolist())) != f:
                raise SystemExit("likw 檔的折和這次的合併 5 折不一樣（要是同一批保留／驗證玩家）")
    for m in mem:
        m["Fp"] = np.concatenate([m["F"]["fit"], m["F"]["val"]])
        m["Gp"] = np.concatenate([m["G"]["fit"], m["G"]["val"]])
    return mem, pool


def questions(pool, per: int, seed: int, players=None):
    pl = pool["player"].copy()
    if players is not None:
        pl = np.where(np.isin(pl, players), pl, -1)            # make_questions 跳過 pid < 0
    return make_questions(pl, pool["y"], per, "test", seed=seed)


def per_game_TO(Fs, mem, ws):
    def side(s):
        return np.mean([sum(w[j] * F[:, :, m["use"][j]] for j in range(len(w)) if m["cn"][m["use"][j]].startswith(s))
                        for F, m, w in zip(Fs, mem, ws)], 0)
    return side("t_"), side("o_")


def qscalars(Gs, qs):
    return np.mean([np.stack([np.nanmean(G[q], 0) for q in qs]) for G in Gs], 0)


def fit_recipe(mem, pool, players, seeds, robust=True):
    """在 players 上學整條流程。回傳 (各主幹權重, 階層模型, 平移係數)。"""
    qs, lab = [], []
    for sd in seeds:
        q, l, _ = questions(pool, 40, sd, players)
        qs += q
        lab.append(l)
    lab = np.concatenate(lab)
    n = np.array([len(q) for q in qs], float)
    ws = [fit_weights(question_tensor(m["Fp"], qs), lab, n, m["use"], m["beta"], 0.001) for m in mem]
    T, O = per_game_TO([m["Fp"] for m in mem], mem, ws)
    d = pack(T, O, pool["hd"], qs)
    mm = fit_model(d, lab, robust=robust)
    th = fit_theta(logits(mm, d), shift_bases(qscalars([m["Gp"] for m in mem], qs), USE), n, lab, 0.0, 0.01)
    return ws, mm, th


def predict(mem, ws, mm, th, Fs, Gs, hd, qs):
    T, O = per_game_TO(Fs, mem, ws)
    n = np.array([len(q) for q in qs], float)
    return apply(logits(mm, pack(T, O, hd, qs)), shift_bases(qscalars(Gs, qs), USE), n, 0.0, th)


def pooled_cv(mem_new, mem_base, pool, seeds, folds: int):
    """同一組折、同一批測試題：新配方 vs A 的配方（證據種類不變、一個抽題種子），整條流程都在折內學。"""
    qt, labt, pqt, f = cv_folds(pool, folds)
    pf = np.array([f[int(p)] for p in pqt])
    allp = np.unique(pool["player"])
    s_new, s_base = np.zeros(len(qt)), np.zeros(len(qt))
    for k in range(folds):
        te = np.nonzero(pf == k)[0]
        trp = np.array([p for p in allp if f.get(int(p), -1) != k])
        qk = [qt[i] for i in te]
        for mem, sds, out in ((mem_new, seeds, s_new), (mem_base, (1,), s_base)):
            mem = [dict(m, Fp=m["Fp_fold"][k]) if "Fp_fold" in m else m for m in mem]   # 學出來的每一手權重：用這一折自己學的
            ws, mm, th = fit_recipe(mem, pool, trp, sds)
            out[te] = score(predict(mem, ws, mm, th, [m["Fp"] for m in mem], [m["Gp"] for m in mem], pool["hd"], qk), labt[te])
        print(f"  折 {k}：新 {s_new[te].mean():.4f}  A 的配方 {s_base[te].mean():.4f}", flush=True)
    src = np.array([pool["src"][q[0]] for q in qt])
    return s_new, s_base, pqt, src


def main(argv=None):
    ap = argparse.ArgumentParser(description="保留＋驗證玩家合併、整條流程折內學的階層模型")
    ap.add_argument("--evidence", nargs=5, action="append", required=True, metavar=("FIT", "CHOICE_JSON", "VAL", "PUB", "PRIV"),
                    help="一個主幹：保留玩家特徵、meta_tied_choice.json、驗證／兩份測試特徵（和 meta_matchmaking 一樣）")
    ap.add_argument("--likc-bins", action="store_true", help="likc 依這一手的難度分三組（要先有 src.move_extra 的 extra_ 檔）")
    ap.add_argument("--likc-learned", action="store_true",
                    help="（v2026-11-18c）likc 換成 src.move_weight 學的每一手加權（likw__<主幹>.npz；合併 5 折每折用自己學的）")
    ap.add_argument("--question-seeds", type=int, nargs="+", default=[1], help="學的時候每位玩家用幾個抽題種子（每個 40 題）")
    ap.add_argument("--baseline-mm", type=Path, required=True, help="目前交的那一份的 mm_choice.json（逐題比、算改了幾題）")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-gain", type=float, default=0.0)
    ap.add_argument("--skip-cv", action="store_true", help="不跑合併 5 折（只產生答案；不會寫 submission，除非 --write-anyway）")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--submission", type=Path, default=None)
    ap.add_argument("--write-anyway", action="store_true")
    a = ap.parse_args(argv)
    ev = load_evidence([tuple(e) for e in a.evidence])
    mem, pool = load_members(ev, a.likc_bins, a.likc_learned, a.folds)
    nh, nv = len(np.unique(pool["player"][pool["src"] == 0])), len(np.unique(pool["player"][pool["src"] == 1]))
    print(f"主幹 {len(mem)} 個 | 保留 {nh} 位 + 驗證 {nv} 位 | likc：{'學的每一手權重' if a.likc_learned else ('依難度分三組' if a.likc_bins else '原本')}"
          f" | 抽題種子 {a.question_seeds}")
    for m in mem:
        print("  證據種類：", " ".join(m["cn"][u] for u in m["use"]))

    cv = None
    if not a.skip_cv:
        mem_base, _ = load_members(ev, False) if (a.likc_bins or a.likc_learned) else (mem, pool)
        s1, s0, pq, src = pooled_cv(mem, mem_base, pool, a.question_seeds, a.folds)
        d = s1 - s0
        cv = {"new": float(s1.mean()), "a_recipe": float(s0.mean()), "gain": float(d.mean()), "se": per_player_se(d, pq),
              "gain_holdout": float(d[src == 0].mean()), "gain_val": float(d[src == 1].mean())}
        print(f"合併 {a.folds} 折（整條流程都在折內學）：A 的配方 {cv['a_recipe']:.4f} → 新 {cv['new']:.4f}："
              f"{cv['gain']:+.4f} ± {cv['se']:.4f}（保留 {cv['gain_holdout']:+.4f}、驗證 {cv['gain_val']:+.4f}）")

    ws, mm, th = fit_recipe(mem, pool, None, a.question_seeds)
    pr = mm.params()
    print("全部玩家上學到：ε {eps_o:.2f}  τ_o {tau_o:.3f}  σ_m {sigma_m:.2f}  σ_b {sigma_b:.2f}".format(**pr))
    for i, (m, w) in enumerate(zip(mem, ws)):
        print(f"  主幹 {i + 1} 每盤權重：" + "  ".join(f"{m['cn'][u]} {x:+.2f}" for u, x in zip(m["use"], w)))

    prev = json.loads(a.baseline_mm.read_text(encoding="utf-8"))
    pev = load_evidence(prev_evidence(prev))
    pm, pw = model_from_params(prev["params"]), np.asarray(prev["shift"]["w"], float)
    rows, changed, far = [], {"pub": 0, "priv": 0}, 0
    lv = {x: i for i, x in enumerate(LEVEL_ORDER)}
    for t in ("pub", "priv"):
        zt = mem[0]["z"][t]
        zp = np.load(pev[0][1][t])
        if not (np.array_equal(zt["player"], zp["player"]) and np.array_equal(zt["set_keys"], zp["set_keys"])):
            raise SystemExit(f"{t}：--evidence 和 --baseline-mm 的測試特徵不是同一批題目")
        qs, keys = test_questions(zt)
        dnew = decide(predict(mem, ws, mm, th, [m["F"][t] for m in mem], [m["G"][t] for m in mem], hd_of(zt), qs))
        dold = decide(mm_apply(pm, pev, t, qs, USE, pw))
        changed[t] = int((dnew != dold).sum())
        far += int((np.abs(dnew - dold) > 1).sum())
        rows += [(k, LEVEL_ORDER[int(x)]) for k, x in zip(keys, dnew)]
        print(f"{t}：{len(qs)} 題，和目前交的不同 {changed[t]} 題")
    worth = cv is not None and cv["gain"] > a.min_gain
    a.out.mkdir(parents=True, exist_ok=True)
    rec = {"likc_bins": a.likc_bins, "likc_learned": a.likc_learned, "question_seeds": a.question_seeds, "params": pr, "shift": {"w": th.tolist()},
           "weights": [{m["cn"][u]: float(x) for u, x in zip(m["use"], w)} for m, w in zip(mem, ws)],
           "sd": [m["sd"].tolist() for m in mem], "pooled_cv": cv, "min_gain": a.min_gain, "worth_it": bool(worth),
           "changed_vs_baseline": changed, "changed_two_levels": far, "evidence": [list(e) for e in a.evidence],
           "baseline_mm": str(a.baseline_mm), "players": {"holdout": nh, "val": nv}}
    (a.out / "pool_choice.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"已寫入 {a.out / 'pool_choice.json'}")
    if a.submission is None:
        return
    if not (worth or a.write_anyway):
        print("合併 5 折沒有進步（或沒跑）：沒有產生 submission；目前交的維持不變")
        return
    a.submission.parent.mkdir(parents=True, exist_ok=True)
    with a.submission.open("w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(["question_id", "pred_rank"])
        wr.writerows(rows)
    print(f"寫入 {a.submission}（{len(rows)} 題；和目前交的不同 {sum(changed.values())} 題，差兩級以上 {far} 題）")


if __name__ == "__main__":
    main()
